"""Judge's own check: marks M1 and M3 with bound (a), exact tau, and tau drawn in each redraw (e7); far cells; Wanderland groups."""
from own import *
sx=xy(S); cell=np.unique((sx//5000).astype(int),axis=0,return_inverse=True)[1].ravel(); nc=cell.max()+1; B=500; K=g.multinomial(nc,np.full(nc,1/nc),size=B)[:,cell].astype(float); K/=K.sum(1,keepdims=True)
def m13(a,b,tt,tp):
    f=lambda x:x@K.T; V=f(a*a+b*b)/2; C=f(a*b); ma,mb=f(a),f(b); Vz=V-(ma**2+mb**2)/2; cz=(C-ma*mb)/Vz; lo=lambda x:np.quantile(x,.025,axis=1)
    x=np.maximum(np.sqrt(np.maximum(cz,0))-tp/np.sqrt(Vz),0)**2; r=[C/V-tt**2/V]
    for s in (tt,-tt): r.append((C+s*(ma+mb)+s*s)/(V+s*(ma+mb)+s*s))
    return lo(x)>=.15,np.min([lo(z) for z in r],0)>=.15
def run(N,T,c,k,tie=False,sd=.1):
    e=world(N,**k); s=e[:,na+nh:]; t=np.sqrt((s*s).mean(1)); f=T/t[:,None]; a=bnd(*byplace(e[:,:na])); z=g.standard_normal((N,ns)); d=T*z if tie else s*f
    x,y=[sd*(np.sqrt(c)*z+np.sqrt(1-c)*g.standard_normal((N,ns)))+d for _ in (0,1)]; gate=a['total'][3]*f[:,0]<=.025
    L=[(np.full((N,1),T),s.std(1)[:,None]*f),(a['total'][3][:,None]*f,a['place'][3][:,None]*f),(a['total'][0][:,None]*f*np.sqrt(26/g.chisquare(26,(N,B))),a['place'][0][:,None]*f*np.sqrt(26/g.chisquare(25,(N,B))))]; r=[]
    for q in L: m1,m3=m13(x,y,*q); r.append('%.3f %.3f both+gate %.3f'%(m1.mean(),m3.mean(),(m1&m3&gate).mean()))
    return r
wd=dict(W); print('cells',nc)
for c,tie in ((.5,False),(.6,False),(.15,False),(.15,True),(.10,True)):
    for T in (.015,.02,.03):
        for n in ('calm','half speed','8% bad 4x'):
            print('sharing %.2f %s true %.3f %-11s'%(c,'tied' if tie else 'free',T,n),'| exact %s | (a) %s | e7 %s'%tuple(run(800,T,c,wd[n],tie)))
