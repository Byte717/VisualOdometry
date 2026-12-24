"""Which limit on s and r fits mark F (mean |e|, sets equal), not rms? Real models as fifth member; stand-ins with own error stretched (s up) or mixed with noise. Seven exposed sets."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z
def ev(U,mod=lambda q,e,w:q):
    R=[]
    for f,(g,E) in U.items():
        w=Z.wts(g); e=E[:,:4].mean(1); q=mod(E[:,4],e,w); n=.8*e+.2*q; m=lambda x:(w*x).sum(); c=lambda v:v-m(v); R.append([m(abs(e)),m(abs(n)),np.sqrt(m(e*e)),np.sqrt(m(n*n)),np.sqrt(m(q*q)),m(q*e),m(c(q)*c(e))/m(c(e)**2),m(e*e)])
    R=np.array(R); s=(R[:,4]/R[:,2]).mean(); r=(R[:,5]/R[:,4]/R[:,2]).mean(); p=np.sqrt((R[:,4]**2).mean()/R[:,7].mean()); b=R[:,5].mean()/R[:,7].mean()
    return s,r,100*(1-R[:,1].mean()/R[:,0].mean()),100*(1-R[:,3].mean()/R[:,2].mean()),100*(1-np.sqrt((R[:,3]**2).mean()/R[:,7].mean())),p,b,R[:,6].mean()
def main(argc,*argv):
    E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; rows=[]
    for k,L in(('',('moge2_vits','moge2_vitb','moge2','moge3','depthpro2_s','depthpro2_b','depthpro2','depthpro2_h','depth_pro')),('_withK',('moge2','moge3','depthvlm','da3_metric','metric3d_v2_vitg','depthpro2','depthpro2_h','depth_pro'))):
        for m in L:
            U={f:v for f,v in Z.load([x+k for x in E4]+[m+k]).items() if f in Z.SETS}; v=ev(U); rows.append((k,*v)); print('%-16s%-6s s %.2f r %.2f | gain |e| %+5.1f, rms by set %+5.1f, pooled rms %+5.1f | pooled s %.2f slope b %.2f, within sets b %.2f | rms formula %.1f'%(m,k,*v,100*(1-np.sqrt((16+v[0]**2+8*v[0]*v[1])/25))))
    X=np.array([r[1:] for r in rows]); ok=X[:,0]<2.2; x=np.c_[np.ones(ok.sum()),X[ok,0]**2+8*X[ok,0]*X[ok,1]]; c=np.linalg.lstsq(x,X[ok,2],rcond=None)[0]; res=X[ok,2]-x@c; print('fit: gain|e| = %.1f %+.2f (s2 + 8 s r), leftover sd %.1f; 5%% at s2+8sr = %.2f, 0%% at %.2f'%(*c,res.std(),(5-c[0])/c[1],-c[0]/c[1]))
    q=(5-c[0])/c[1]; z=-c[0]/c[1]; print('largest r for +5%% mean |e|:',{s:round((q-s*s)/(8*s),2) for s in(1,1.25,1.5,1.75,2)},'largest s for +5% at slope b:',{b:round(float(np.sqrt(max(q-8*b,0))),2) for b in(.3,.4,.5,.6,.7,.8)},'for 0% at slope b:',{b:round(float(np.sqrt(max(z-8*b,0))),2) for b in(.3,.4,.5,.6,.7,.8)})
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
