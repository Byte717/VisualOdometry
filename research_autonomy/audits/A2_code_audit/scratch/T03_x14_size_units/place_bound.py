"""Bound for candidate 1: if all of the photo-to-photo spread at a fixed direction ('same') averaged out inside places, the place-level scatter would be sqrt(up_down^2 - same^2). RELLIS share by count.py's formula with that curve."""
import json, csv, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
K=json.load(open(X+'result/key.json'))
A=[{r['number'].strip().zfill(3): r for p in range(1,6) for r in csv.DictReader(open(f'{X}answers/{q}{p}.csv'))} for q in 'ab']
t=next(x for x in json.load(open(X+'size.json')) if x['set']=='RELLIS-3D'); W=1024; P=np.array([1,2,4,8,16,32,64,96.])
ANG={'right':0,'down-right':45,'down':90,'down-left':135,'left':180,'up-left':225,'up':270,'up-right':315}
c=lambda d: np.sqrt(.5+np.sin(np.pi/4)/(np.pi/2)*np.cos(np.deg2rad(2*d)))
def sh(ud,lr,side,pct):
    x=pct/100*W/9; f=lambda x,y: (np.interp(np.log(x),np.log(P),y)/t['matters'])**2 if x>0 else 0
    return f(x*c(ANG[side]-90),ud)+f(x*c(ANG[side]),lr)
tp=t['turn push']; ud=np.array(tp['up_down']); sm=np.array(tp['same']); lr=np.array(tp['left_right'])
for name,U in (('code',ud),('place bound',np.sqrt(np.maximum(ud**2-sm**2,0)))):
    Y=[]
    for k in [k for k in K if k['set']=='RELLIS-3D' and k['role']=='real']:
        a,b=A[0][k['r1']],A[1][k['r2']]
        if a['verdict'].strip()==b['verdict'].strip()=='wrong': Y.append(np.mean([sh(U,lr,x['side'].strip(),float(x['size'].strip().rstrip('% '))) for x in (a,b)]))
    print(name,'share all %.3f without largest %.3f'%(np.mean(Y),np.mean(sorted(Y)[:-1])))
