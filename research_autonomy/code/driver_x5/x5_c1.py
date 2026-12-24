"""Descriptive look at C1's saved per-photo results (already scored, exposed). Weights: photos equal within a site, sites equal within a set, sets equal."""
import gzip, json, math, re, statistics as st, sys, tarfile
from collections import defaultdict
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x4_shared as X
F=st.fmean; B=X.B; R=B+'results/r4_C1/runs/'; SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; FR=['ZEDD','RELLIS-3D','FIORD']
def site(f,r):
    i=r['id']; return re.match(r'scene\d+',i).group(0) if f=='HAMMER' else '/'.join(i.split('/')[1:4]) if f=='DIODE' else str(int(i)//8) if f=='NYUv2' else str(int(i.split('/')[1])//80) if f=='DDAD' else r['scene']
def load(f,gate=False):
    D={}
    for s in ('b0','b1','b2'):
        for l in open(R+s+('/gate.jsonl' if gate else f'/panel/{f}.jsonl')):
            r=json.loads(l)
            if r['v']!=0 or (gate and r['family']!=f): continue
            d=D.setdefault(r['id'],dict(id=r['id'],site=r['scene'] if gate else site(f,r),old=r['e_old'],new=[],role=r.get('role'))); d['new'].append(r['e_new'])
    S=defaultdict(list); [S[d['site']].append(d) for d in D.values()]
    for v in S.values():
        for d in v: d['w']=1/len(S)/len(v); d['a']=F(d['new'])-d['old']; d['as']=[x-d['old'] for x in d['new']]
    return list(D.values())
wm=lambda x,w: sum(a*b for a,b in zip(x,w))/sum(w)
def wc(x,y,w): mx,my=wm(x,w),wm(y,w); return wm([(a-mx)*(b-my) for a,b in zip(x,y)],w)
def ens():
    t=tarfile.open(B+'results/r4_C1/dimed_ensemble.tgz'); E=defaultdict(dict)
    for m in X.MEM:
        for ds in SETS:
            for l in t.extractfile(f'results/main/{m}/{ds}.jsonl'):
                f=re.search(rb'"filename":\s*"([^"]+)"',l).group(1).decode()
                if ds=='ETH3D' and X.locked(f.split('/')[0]): continue
                s=json.loads(l)['metric_scale']
                if s and s>0: E[ds,f][m]=-math.log(s)
    return {k:F(v.values()) for k,v in E.items() if len(v)==4}
def main(argc,*argv):
    D={f:load(f) for f in SETS+FR}
    print('1. applied correction inside each set: sd, agreement between seeds, share that is family mean; |e| old, new (mean over seeds), new with predictions averaged over seeds, midpoint to MoGe-2')
    T=[0]*4
    for f in SETS+FR:
        v=D[f]; w=[d['w'] for d in v]; a=[d['a'] for d in v]; sd=math.sqrt(wc(a,a,w)); c=F([wc([d['as'][i] for d in v],[d['as'][j] for d in v],w)/math.sqrt(wc([d['as'][i] for d in v],[d['as'][i] for d in v],w)*wc([d['as'][j] for d in v],[d['as'][j] for d in v],w)) for i,j in ((0,1),(0,2),(1,2))])
        q=[wm([abs(d['old']) for d in v],w),wm([F(map(abs,d['new'])) for d in v],w),wm([abs(F(d['new'])) for d in v],w),wm([abs(d['old']+d['a']/2) for d in v],w)]
        if f in SETS: T=[x+y/7 for x,y in zip(T,q)]
        print('  %-10s photos %4d applied mean %+.3f sd %.3f seed agreement %.2f | %.3f %.3f %.3f %.3f'%(f,len(v),wm(a,w),sd,c,*q))
    print('  macro of seven', ['%.4f'%x for x in T])
    print('2. camera or size? applied correction against the camera part and the size part of what MoGe-2 needs')
    for f,n in (('zedd','ZEDD'),('rellis','RELLIS-3D'),('fiord','FIORD')):
        G=defaultdict(dict)
        for l in gzip.open(B+f'experiments/R2/gate1_records/{f}.jsonl.gz','rt'):
            r=json.loads(l); G[r['id']][r['arm']]=r['e_med']
        v=[d for d in D[n] if d['id'] in G]; w=[d['w'] for d in v]; k=[-G[d['id']]['moge2/K'] for d in v]; c=[-(G[d['id']]['moge2/U']-G[d['id']]['moge2/K']) for d in v]; a=[d['a'] for d in v]; cor=lambda x,y: wc(x,y,w)/math.sqrt(wc(x,x,w)*wc(y,y,w))
        print('  %-10s matched %d of %d | needed: camera %+.3f, size %+.3f; applied %+.3f | correlation of applied with camera part %.2f, with size part %.2f'%(n,len(v),len(D[n]),wm(c,w),wm(k,w),wm(a,w),cor(a,c),cor(a,k)), '| |size error| before %.3f after %.3f'%(wm([abs(x) for x in k],w),wm([abs(y-x) for x,y in zip(k,a)],w)))
    print('3. fifth member G5 by set, and with the set means of C1 and MoGe-2 removed (member bias made equal to the ensemble)')
    E=ens(); tot=defaultdict(float)
    for f in SETS:
        v=[]
        for d in D[f]:
            i=d['id']; e=E.get((f,i))
            if e is None:
                for alt in (i.replace('__','/'),i+'.png',i.rsplit('.',1)[0]):
                    if (f,alt) in E: e=E[f,alt]
            if e is not None: d['ens']=e; v.append(d)
        if len(v)<.9*len(D[f]): print('  ',f,'ids do not match',D[f][0]['id'],[k for k in E if k[0]==f][:1],len(v)); continue
        w=[d['w'] for d in v]; me=wm([d['ens'] for d in v],w); mc=wm([F(d['new']) for d in v],w); mo=wm([d['old'] for d in v],w)
        q=dict(ens=wm([abs(d['ens']) for d in v],w),c1=wm([F([abs(.8*d['ens']+.2*x) for x in d['new']]) for d in v],w),mo=wm([abs(.8*d['ens']+.2*d['old']) for d in v],w),c1c=wm([F([abs(.8*d['ens']+.2*(x-mc+me)) for x in d['new']]) for d in v],w),moc=wm([abs(.8*d['ens']+.2*(d['old']-mo+me)) for d in v],w),shift=wm([abs(d['ens']+.2*(mc-me)) for d in v],w))
        for k,x in q.items(): tot[k]+=x/7
        print('  %-8s ens bias %+.3f |e| %.3f | +C1 %+.1f%% +MoGe-2 %+.1f%% | biases made equal: +C1 %+.1f%% +MoGe-2 %+.1f%% | only the shift C1 causes %+.1f%%'%(f,me,q['ens'],*[100*(1-q[k]/q['ens']) for k in('c1','mo','c1c','moc','shift')]))
    print('  macro: +C1 %+.1f%% +MoGe-2 %+.1f%% | biases equal: +C1 %+.1f%% +MoGe-2 %+.1f%% | shift only %+.1f%%'%tuple(100*(1-tot[k]/tot['ens']) for k in('c1','mo','c1c','moc','shift')))
    print('4. gate sites: applied sd and seed agreement, per family')
    for f in ('ARKitScenes','Argoverse2','Hypersim','MetricScenes','PanoInfinigen','TartanAirV2'):
        v=[d for d in load(f,True) if d['role']=='gate']; S=defaultdict(list); [S[d['site']].append(d) for d in v]
        for s in S.values():
            for d in s: d['w']=1/len(S)/len(s)
        w=[d['w'] for d in v]; a=[d['a'] for d in v]; c=F([wc([d['as'][i] for d in v],[d['as'][j] for d in v],w)/math.sqrt(wc([d['as'][i] for d in v],[d['as'][i] for d in v],w)*wc([d['as'][j] for d in v],[d['as'][j] for d in v],w)) for i,j in ((0,1),(0,2),(1,2))])
        print('  %-14s photos %3d needed sd %.3f applied sd %.3f seed agreement %.2f'%(f,len(v),math.sqrt(wc([d['old'] for d in v],[d['old'] for d in v],w)),math.sqrt(wc(a,a,w)),c))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
