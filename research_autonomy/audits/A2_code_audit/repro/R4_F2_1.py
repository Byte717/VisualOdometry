import csv, json, os, sys
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../experiments/X14_old_truth'); sys.path.insert(0,H)
from count import SIDE, near
K=json.load(open(H+'/result/key.json'))
A=[{r['number'].strip().zfill(3):r for p in range(1,6) for r in csv.DictReader(open(f'{H}/answers/{q}{p}.csv'))} for q in 'ab']
V=lambda k,h:A[h][k[f'r{h+1}']]
found=lambda k,h:V(k,h)['verdict'].strip()=='wrong' and near(SIDE.get(V(k,h)['side'].strip()),k['fault']['direction'])
for s in ('KITTI','DDAD','RELLIS-3D','ETH3D','HAMMER','ZEDD','FIORD'):
    for k in K:
        if k['set']==s and k['role']=='plant':
            print(s,k['fault'],[(V(k,h)['verdict'],V(k,h)['side'],found(k,h)) for h in (0,1)])
print('made-up')
for k in K:
    if k['set']=='made-up': print(k['role'],k.get('fault'),[(V(k,h)['verdict'],V(k,h)['side'],V(k,h)['size']) for h in (0,1)])
print('unplanted disagreements')
for k in K:
    if k['role']=='real' and V(k,0)['verdict']!=V(k,1)['verdict']: print(k['set'],[V(k,h)['verdict'] for h in (0,1)])
