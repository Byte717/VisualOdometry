import json,gzip,re,hashlib,numpy as np
from lib import O
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'
E4=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
G={}
for z,n in(('zedd','ZEDD'),('rellis','RELLIS-3D'),('fiord','FIORD')):
    for l in gzip.open(R+f'experiments/R2/gate1_records/{z}.jsonl.gz','rt'):
        r=json.loads(l)
        if r['arm']=='ensemble/U': G[n,r['id']]=r['e_med']
def e(i):
    f,n=i.split('/',1)
    if f in('ZEDD','RELLIS-3D','FIORD'): return G.get((f,n),G.get((f,i)))
    try: return np.mean([O[m][f][n] for m in E4])
    except KeyError: return None
lk=lambda s:int(hashlib.sha256(('v6split1:eth3d:'+s).encode()).hexdigest(),16)%100>=80
for f in('b1_stage1','b2_stage1','b2_qwen_stage1','b3_stage1'):
    ee=[];c=[];miss=[];fam={};N=0
    for l in open(R+f'results/r4_B/{f}.jsonl'):
        i=re.search(r'"id": ?"([^"]+)"',l).group(1)
        if i.startswith('ETH3D') and lk(i.split('/')[1]): print('locked!'); continue
        r=json.loads(l); N+=1; fam[r['family']]=fam.get(r['family'],0)+1
        if not r['covered'] or r['c'] is None: continue
        x=e(i)
        if x is None: miss.append(i); continue
        ee.append(x); c.append(r['c'])
    s=json.load(open(R+f'results/r4_B/score/{f}.json')); ee=np.array(ee);c=np.array(c); src=ee+c
    imp=np.sqrt(s['sd_ens']**2+s['sd_src']**2-2*s['corr']*s['sd_ens']*s['sd_src'])
    print(f,N,'covered',len(c)+len(miss),'missing',miss[:3],len(miss),'| sd_ens %.3f sd_src %.3f ratio %.2f corr %.2f'%(ee.std(),src.std(),src.std()/ee.std(),np.corrcoef(ee,src)[0,1]),'| stored %.3f %.3f %.2f %.2f'%(s['sd_ens'],s['sd_src'],s['ratio'],s['corr']),'| sd(c) %.4f implied %.4f'%(c.std(),imp))
print(fam)
