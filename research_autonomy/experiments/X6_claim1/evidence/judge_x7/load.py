"""Exposed per-photo errors of the five models (locked ETH3D rows skipped while reading), own file for the last judge."""
import collections, gzip, hashlib, json, re
import numpy as np
ROOT='/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main'; REPO='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
M=['moge2','metricanything_pointmap','unidepth_v2','unik3d','foundationgeo']
def locked(f): return int(hashlib.sha256(('v6split1:eth3d:'+f.split('/')[0]).encode()).hexdigest(),16)%100>=80
def place(s,f):
    p=f.split('/')
    return p[0] if s in('KITTI','ETH3D') else '/'.join(p[1:4]) if s=='DIODE' else re.match(r'scene\d+',p[0])[0] if s=='HAMMER' else str(int(f)//8) if s=='NYUv2' else str(int(p[1])//80) if s=='DDAD' else f
o={}
for s in('NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER'):
    d=[]
    for q in('','_withK'):
        for m in M:
            x={}
            for l in open(f'{ROOT}/{m}{q}/{s}.jsonl'):
                r=json.loads(l)
                if s=='ETH3D' and locked(r['filename']): continue
                x[r['filename']]=-np.log(r['metric_scale'])
            d.append(x)
    ids=sorted(set.intersection(*map(set,d))); o[s+'/e']=np.array([[x[i] for i in ids] for x in d]).reshape(2,5,-1); u=np.unique([place(s,i) for i in ids],return_inverse=True)[1]; o[s+'/p']=u
for s,f in(('ZEDD','zedd'),('RELLIS-3D','rellis'),('FIORD','fiord')):
    d,sc=collections.defaultdict(dict),{}
    for r in map(json.loads,gzip.open(f'{REPO}/experiments/R2/gate1_records/{f}.jsonl.gz','rt')):
        m,q=r['arm'].rsplit('/',1)
        if m in M: d[m,q][r['id']]=r['e_med']; sc[r['id']]=r['scene']
    ids=sorted(sc); o[s+'/e']=np.array([[[d[m,q][i] for i in ids] for m in M] for q in 'UK']); o[s+'/p']=np.unique([sc[i] for i in ids],return_inverse=True)[1]
np.savez('/private/tmp/claude-501/s/926784174036/scratchpad/judge_x7/e.npz',**o)
for k in o:
    if k.endswith('/p'): print(k,len(o[k]),o[k].max()+1)
