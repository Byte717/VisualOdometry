import csv,json,os
H=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../experiments/X14_old_truth'); K=json.load(open(H+'/result/key.json'))
A=[{r['number'].strip().zfill(3):r for p in range(1,6) for r in csv.DictReader(open(f'{H}/answers/{q}{p}.csv'))} for q in 'ab']
for k in K:
    if k['set']=='FIORD' or k['set']=='RELLIS-3D':
        v=[A[h][k[f'r{h+1}']] for h in (0,1)]
        if any(x['verdict'].strip()=='wrong' for x in v): print(k['set'],k['role'],k['id'],k.get('place'),k['r1'],k['r2'],[(x['verdict'],x['side'],x['size']) for x in v])
