import json, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
S=json.load(open(X+'size.json')); U={u['set']:u for u in json.load(open(X+'units.json'))}
P=np.array([1,2,4,8,16,32,64,96.])
T4={'NYUv2':.053,'KITTI':.046,'ETH3D':.041,'iBims-1':.129,'DDAD':.034,'DIODE':.047,'HAMMER':.149,'ZEDD':.286,'RELLIS-3D':.039,'FIORD':.076}
def cross(px,y,want):
    for k in range(len(px)):
        if y[k]>=want: return float(px[k]) if k==0 else float(np.exp(np.interp(want,[y[k-1],y[k]],np.log([px[k-1],px[k]]))))
for t in S:
    s=t['set']; u=U[s]; out=[s]
    for kind,k in (('turn',1.),('shift',t['near_over_median'])):
        px=k*P; ud=t[kind+' push']['up_down']; lr=t[kind+' push']['left_right']; sm=t[kind+' push']['same']
        uu=u['unit'][kind]; lrs=(np.interp(np.log(uu),np.log(px),lr)/t['matters'])**2
        # directional part only (upper bound of within-place averaging)
        dirp=[np.sqrt(max(a*a-b*b,0)) for a,b in zip(ud,sm)]
        out+=[kind,'lr_share',round(lrs,3),'need',cross(px,ud,t['matters']) and round(cross(px,ud,t['matters']),2),'need_T4',cross(px,ud,T4[s]) and round(cross(px,ud,T4[s]),2),'need_dir_only',cross(px,dirp,t['matters']) and round(cross(px,dirp,t['matters']),2)]
    print(*out)
