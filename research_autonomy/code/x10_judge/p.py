import numpy as np
from r import T
rng=np.random.default_rng(0)
# 1. step B power: 8 camera groups drawn from the exposed ones (+ARKit video, Argoverse 2 as reported by g.py: |e| .108/.108, .029/.024), few places each
G=[t['A'][:,:2] for t in T.values()]
two=[np.array([[.108,.1078]]),np.array([[.029,.0236]])]
def draw(shrink,places):
    m=[]
    for j in rng.integers(12,size=8):
        if j<10:
            a=G[j]; z=a[rng.integers(len(a),size=min(places,len(a)))].mean(0)
        else:
            z=two[j-10][0]*np.exp(rng.normal(0,.05,2))
        m.append([z[0],z[0]-(z[0]-z[1])*shrink])
    return np.array(m)
for places in (6,15):
  for sh in (1,.6,.35,0):
    c=np.zeros(3); g=[]
    for _ in range(600):
        m=draw(sh,places); gain=1-m[:,1].mean()/m[:,0].mean(); i=rng.integers(8,size=(400,8)); b=1-m[i,1].mean(1)/m[i,0].mean(1)
        worse=((m[:,1]/m[:,0]-1)>.05).sum(); g.append(gain)
        ok=gain>=.08 and np.percentile(b,2.5)>0 and worse<=1
        c+= [ok, gain<.05, gain>=.05]
    print('step B: %d places a group, true effect x%.2f: mean gain %.1f%%, PASS %.2f, KILL %.2f, gain>=5%% %.2f'%(places,sh,100*np.mean(g),*(c/600)))
# 2. K7 step 1: means and spreads as published / ZEDD bias; what the |e| mark does when only the set averages have opposite sign
A=np.array([[x] for x in [0]])
import r as R
zu=np.array([x[2].mean() for x in R.D['ZEDD']]); print('ZEDD ensemble mean %+.3f sd %.3f mean|e| %.3f (46 scenes)'%(zu.mean(),zu.std(ddof=1),abs(zu).mean()))
for rr in (0,.3,.45,.6,.8):
    C=np.array([[.252**2,rr*.252*.218],[rr*.252*.218,.218**2]]); res=[]
    for off in (1,0):
        x=rng.multivariate_normal([.145*off,-.10*off],C,size=(20000,18)); av=x.mean(2); g=1-abs(av).mean(1)/abs(x[:,:,1]).mean(1)
        co=np.array([np.corrcoef(q.T)[0,1] for q in x[:4000]]); res.append((100*(1-abs(av).mean()/abs(x[:,:,1]).mean()),((g[:4000]>=.10)&(co<=.3)).mean(),(g>=.10).mean()))
    print('K7 r=%.2f: with opposite set averages gain %.0f%% pass %.2f (|e| mark alone %.2f) ; averages removed gain %.0f%% pass %.2f'%(rr,*res[0],*res[1][:2]))
# 3. scan judge: best combination with the ensemble in rooms (ensemble spread .10), rooms = .40 of the error
for s,rho in ((.15,0),(.15,.3),(.15,.45),(.10,.3),(.20,.3)):
    a=.10; w=(a*a-rho*a*s)/(a*a+s*s-2*rho*a*s); w=max(w,0); v=((1-w)**2*a*a+w*w*s*s+2*w*(1-w)*rho*a*s)**.5
    print('scan judge spread %.2f corr %.2f: best weight %.2f, rooms -%.0f%%, all photos -%.1f%%'%(s,rho,w,100*(1-v/a),40*(1-v/a)))
# 4. flash: error from relief error when size is read from differences of 1/depth
for zn,zf in ((1,1.5),(2,3),(3,4)):
    w=2912*.015*(1/zn-1/zf); print('flash %g/%g m: %.1f px; penumbra of a 4 mm lamp %.1f px; %.1f px at 1024'%(zn,zf,w,w*4/15,w*1024/4032))
for fl in (.05,.1,.2):   # model flattens relief z-z0 by fl around far wall: 1/zn'-1/zf'
    zn,zf=2.,3.; zn2=zf-(zf-zn)*(1-fl); print('  relief %d%% too flat -> size read wrong by ln %.3f'%(100*fl,np.log((1/zn-1/zf)/(1/zn2-1/zf))))
# 5. buyers' photos as fifth member: near range share .63 of error; needed gain there
for g in (.08,.15,.2): print('gain %.0f%% on rooms+tables only -> all %.1f%%'%(100*g,63*g))
