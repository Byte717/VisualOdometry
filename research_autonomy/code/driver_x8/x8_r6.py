import numpy as np, x8_recount as Q
ms=['moge2','metricanything_pointmap','unidepth_v2','unik3d']
for t in('','_withK'):
    R={m:Q.read(m+t) for m in ms}; k=[x for x in R['moge2'] if x[0]=='NYUv2']; E=np.array([[R[m][x] for m in ms] for x in k]); a,b=E[:,:2].mean(1),E[:,2:].mean(1)
    print(t or 'no camera','photos',len(k),'raw %.3f'%np.sqrt((a*b).mean()),'averages removed %.3f'%np.sqrt(((a-a.mean())*(b-b.mean())).mean()),'two-line average rms, removed %.3f'%((a+b)/2-(a+b).mean()/2).std())
