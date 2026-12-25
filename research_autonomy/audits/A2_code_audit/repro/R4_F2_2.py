import json,os,numpy as np
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../experiments/X14_old_truth')
t=json.load(open(H+'/size.json'));u={r['set']:r for r in json.load(open(H+'/units.json'))};P=[1,2,4,8,16,32,64,96]
for r in t:
    s=r['set']; o=[s,r['photos']]
    for k,f in (('turn',1),('shift',r['near_over_median'])):
        x=u[s]['unit'][k]
        for n in ('left_right','up_down'):
            v=np.interp(np.log(x),np.log([f*p for p in P]),r[k+' push'][n]); o.append((k,n,x,round(float((v/r['matters'])**2),3)))
    print(o)
# side -> push: check that 'matters' px reproduces from size.json for both directions separately
for r in t:
    y=r['turn push']['up_down']; a=r['turn push']['scatter']
    print(r['set'],'monotone up_down',bool(np.all(np.diff(y)>0)),np.round(y,3).tolist())
K=json.load(open(H+'/result/key.json'))
for s in ('FIORD','ETH3D','HAMMER'):
    q=[(k['role'],k.get('place'),k['id']) for k in K if k['set']==s]; print(s,q)
