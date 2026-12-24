"""Exposed photos, true camera given: every published model outside the ensemble as fifth member of the four; s, r uncentred, within-set r and s, gain."""
import sys
import numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/926784174036/scratchpad')
import x7_c2 as Z
def main(argc,*argv):
    E4=[m+'_withK' for m in('metricanything_pointmap','foundationgeo','unidepth_v2','unik3d')]
    for x in('moge2','moge3','depthvlm','da3_metric','metric3d_v2_vitg','depthpro2','depthpro2_h','depth_pro'):
        U=Z.load(E4+[x+'_withK']); R=[]
        for f,(g,E) in U.items():
            w=Z.wts(g); e=E[:,:4].mean(1); q=E[:,4]; c=lambda v:v-(w*v).sum(); n=.8*e+.2*q; ec,qc=c(e),c(q)
            R.append([(w*abs(e)).sum(),(w*abs(n)).sum(),np.sqrt((w*q*q).sum()/(w*e*e).sum()),(w*q*e).sum()/np.sqrt((w*q*q).sum()*(w*e*e).sum()),np.sqrt((w*qc*qc).sum()/(w*ec*ec).sum()),(w*qc*ec).sum()/np.sqrt((w*qc*qc).sum()*(w*ec*ec).sum()),(w*abs(.8*e+.2*(qc+(w*e).sum()))).sum()])
        R=np.array(R); m=R.mean(0); print('%-17s sets %d s %.2f r %.2f | within s %.2f r %.2f | gain %+.1f%% means equal %+.1f%% | r per set'%(x,len(R),*m[2:6],100*(1-m[1]/m[0]),100*(1-m[6]/m[0])),np.round(R[:,5],2))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
