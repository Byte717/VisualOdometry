"""Synthetic street (geo.picture): size.py's sparse reader drops moved laser points that land where it has no neighbours; an oracle uses the dense ray-cast depth (sky = 300 m) at the landing pixel."""
import sys, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
sys.path.insert(0, X)
import geo, size
w,h,f=640,480,560.
out=[]
for seed in range(100,110):
    _, d, K = geo.picture('street', seed)
    B=geo.world('street',seed); v,u=np.mgrid[:h,:w]; Dr=np.stack([(u-K[0,2])/f,(v-K[1,2])/f,np.ones((h,w))],-1).reshape(-1,3); t,_,_=geo.cast(B,np.zeros(3),Dr); dense=np.where(np.isfinite(t),t,300.).reshape(h,w)
    vv,uu=np.nonzero(d>0); D=d[vv,uu].astype(float); R=size.reader(d.astype(float),True); i=np.random.default_rng(0).permutation(len(D))[:size.N]
    z0=size.push(np.log(D[i]/R(np.stack([uu[i]+.01,vv[i]],1).astype(float))))[0]
    o0=size.push(np.log(D[i]/dense[vv[i],uu[i]]))[0]
    for px in (4,8):
        for deg in (90,270):
            q=size.move(uu[i],vv[i],D[i],f,'turn',px,deg,0.)
            r=R(q); lost=float(np.mean(~np.isfinite(r)))
            p_code=size.push(np.log(D[i]/r))[0]-z0
            x,y=np.rint(q[:,0]).astype(int),np.rint(q[:,1]).astype(int); ok=(x>=0)&(x<w)&(y>=0)&(y<h)
            p_or=size.push(np.log(D[i][ok]/dense[y[ok],x[ok]]))[0]-o0
            out.append((seed,px,deg,lost,p_code,p_or))
o=np.array(out)
for px in (4,8):
    for deg in (90,270):
        k=(o[:,1]==px)&(o[:,2]==deg); print('px',px,'deg',deg,'lost pts %.3f'%o[k,3].mean(),'push code %.4f'%o[k,4].mean(),'oracle %.4f'%o[k,5].mean())
    k=o[:,1]==px; print('  px',px,'rms code %.4f oracle %.4f'%(np.sqrt(np.mean(o[k,4]**2)),np.sqrt(np.mean(o[k,5]**2))))
