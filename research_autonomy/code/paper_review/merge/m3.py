# mean within-set error correlation, same image encoder family against different, only pairs from different lines
import itertools,numpy as np
from m1 import rd,S7
def run(names,suf,bb,line):
    R={m:rd(m+('' if m in('metric3d_v2','metricanything_depthmap') else suf)) for m in names}
    ks=[k for k in sorted(R[names[0]]) if all(np.isfinite(R[m].get(k,np.nan)) for m in names)]
    s=np.array([k[0] for k in ks]); E={m:np.array([R[m][k] for k in ks]) for m in names}
    out={'same line':[], 'same enc v2':[],'same enc v3':[],'diff enc':[]}
    for a,b in itertools.combinations(names,2):
        r=np.mean([np.corrcoef(E[a][s==f],E[b][s==f])[0,1] for f in S7])
        k='same line' if line[a]==line[b] else 'diff enc' if bb[a]!=bb[b] else 'same enc '+bb[a]
        out[k].append((round(float(r),2),a,b))
    print(suf or 'U',len(ks)); 
    for k,v in out.items(): print('  ',k,len(v),round(np.mean([x[0] for x in v]),3) if v else '-')
bb=dict(moge2='v2',moge3='v2',metricanything_pointmap='v2',foundationgeo='v3',unidepth_v2='v2',unik3d='v2',depth_pro='v2',depthpro2='v3',metricanything_depthmap='v3',metric3d_v2='v2',da3_metric='v2',depthvlm='vlm')
line=dict(moge2='M',moge3='M',metricanything_pointmap='M',foundationgeo='F',unidepth_v2='U',unik3d='U',depth_pro='D',depthpro2='D',metricanything_depthmap='A',metric3d_v2='3',da3_metric='T',depthvlm='V')
run(['moge2','moge3','metricanything_pointmap','foundationgeo','unidepth_v2','unik3d','depth_pro','depthpro2'],'',bb,line)
import os
D='/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'
print([x for x in sorted(os.listdir(D)) if 'da3' in x or 'vlm' in x or 'metric3d' in x])
K=['moge2','moge3','metricanything_pointmap','foundationgeo','unidepth_v2','unik3d','depth_pro','depthpro2','metricanything_depthmap','metric3d_v2']+[m for m in('da3_metric','depthvlm') if os.path.isdir(D+m+'_withK')]
run(K,'_withK',bb,line)
