import json, math, collections as C
import numpy as np
R=[json.loads(l) for l in open('records/records.jsonl')]
A={}
for r in R:
    if r.get('arm') and r.get('kind')!='x17ref' and r['arm']!='ID': A[(r['id'],r['arm'])]=r
ids=sorted({k[0] for k in A}); drv={i:A[i,'T']['scene'] for i in ids}; day={i:A[i,'T']['day'] for i in ids}
print(len(ids),'photos',len(set(drv.values())),'drives',len(A),'records')
def dm(d,sub=None):
    g=C.defaultdict(list)
    for i in (sub or ids): g[drv[i]].append(d[i])
    return float(np.mean([np.mean(v) for v in g.values()]))
W=lambda arm,w,k: {i:A[i,arm]['win'][w][k] for i in ids}
diff=lambda a,b:{i:a[i]-b[i] for i in ids}
for a in ['T','L','SW','MI','GR','RC','RL','P2','P43']:
    print(a,'fov %.4f v %.5f'%(dm(W(a,'L','fov')),dm(W(a,'L','v'))))
for a in ['RL','RC']:
    d=diff(W(a,'L','fov'),W('L','L','fov')); print(a,'-L deg max %.4f mean %.4f'%(max(map(abs,d.values())),dm(d)),'dv %.5f'%dm(diff(W(a,'L','v'),W('L','L','v'))))
cut=dm(diff(W('L','L','v'),W('T','L','v'))); print('cut %.5f'%cut)
for a in ['SW','MI','GR','P2','P43']:
    d=dm(diff(W(a,'L','v'),W('T','L','v'))); print(a,'sides %.5f share %.4f'%(d,d/cut))
DH=dm(diff(W('HC','HC','v'),W('T','HC','v'))); print('D_H %.5f rho %.4f'%(DH,DH/cut))
def g(arm,w,i):
    r=A[i,arm]; x,y,ww,hh=r['win'][w]['rect']; H,Wd=r['hw']; return math.log(r['win'][w]['f_px']/(math.hypot(H,Wd)/2))
gH={i:g('HC','HC',i)-g('T','HC',i) for i in ids}; gL={i:g('L','L',i)-g('T','L',i) for i in ids}
print("rho' %.4f"%(dm(gH)/dm(gL)))
# step-1 identity
for a in ['T','L']:
    o={i:A[i,a]['ident']['D_obs'] for i in ids}; p={i:A[i,a]['ident']['D_pred'] for i in ids}
    rat=[o[i]/p[i] for i in ids]
    print(a,'R %.5f D_obs %.4f D_pred %.4f per-photo ratio %.4f..%.4f max|o-p| %.4f min|p| %.4f'%(dm(o)/dm(p),dm(o),dm(p),min(rat),max(rat),max(abs(o[i]-p[i]) for i in ids),min(map(abs,p.values()))))
    for dy in sorted(set(day.values())):
        s=[i for i in ids if day[i]!=dy]; print('  without',dy,'%.5f'%(dm(o,s)/dm(p,s)))
    s=[i for i in ids if day[i]=='2011_09_26']; print('  0926 %.5f'%(dm(o,s)/dm(p,s)))
# extras
print('true fov', dm({i:A[i,'T']['fov_true_ref'] for i in ids}), dm({i:A[i,'L']['fov_true_ref'] for i in ids}))
for a in ['T','P2','P43','HC']:
    k=[k for k in A[ids[0],a]['win']]; print(a,k,{w:round(dm(W(a,w,'v')),4) for w in k},A[ids[0],a]['hw'],A[ids[0],a]['tokens'],round(math.sqrt(np.prod(A[ids[0],a]['hw'])/A[ids[0],a]['tokens']),2))
