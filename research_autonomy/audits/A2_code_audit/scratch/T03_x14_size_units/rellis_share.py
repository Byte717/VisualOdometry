import json, csv, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
K=json.load(open(X+'result/key.json'))
A=[{r['number'].strip().zfill(3): r for p in range(1,6) for r in csv.DictReader(open(f'{X}answers/{q}{p}.csv'))} for q in 'ab']
S={t['set']:t for t in json.load(open(X+'size.json'))}; U={u['set']:u for u in json.load(open(X+'units.json'))}
ANG={'right':0,'down-right':45,'down':90,'down-left':135,'left':180,'up-left':225,'up':270,'up-right':315}
P=np.array([1,2,4,8,16,32,64,96.])
def share(s, side, pct):
    t=S[s]; x=pct/100*U[s]['width']/9; a=np.deg2rad(np.linspace(ANG[side]-22.5, ANG[side]+22.5, 4001))
    # exact: mean over directions of the squared scatter, then / S^2
    ud=np.interp(np.log(np.maximum(x*abs(np.sin(a)),1e-9)), np.log(P), t['turn push']['up_down'])
    lr=np.interp(np.log(np.maximum(x*abs(np.cos(a)),1e-9)), np.log(P), t['turn push']['left_right'])
    exact=float(np.mean(ud**2+lr**2))/t['matters']**2
    return x, exact
for s in ('RELLIS-3D','FIORD'):
    rows=[k for k in K if k['set']==s and k['role']=='real']; Y=[]
    for k in rows:
        a,b=A[0][k['r1']],A[1][k['r2']]
        if a['verdict'].strip()==b['verdict'].strip()=='wrong':
            r=[share(s,x['side'].strip(),float(x['size'].strip().rstrip('% '))) for x in (a,b)]
            Y.append(np.mean([y for _,y in r])); print(s,k['id'][:40],[x['side'] for x in (a,b)],[round(x,2) for x,_ in r],[round(y,3) for _,y in r])
    print(s,'share all',round(np.mean(Y),3),'without largest',round(np.mean(sorted(Y)[:-1]),3) if len(Y)>1 else None)
