import json, numpy as np, a4
from a1 import load
def dd(f, lo=0):
    return [q for q in a4.L(f) if q['seed'] >= lo]
W={'foot':('busy','poor','crowd'),'road':('truck','jam')}; N={'0':'right','small':'small','+s10':'side 10','+d10':'down 10','+a10':'ahead 10','+s25':'side 25','+d25':'down 25','+a25':'ahead 25'}
tot=[0,0]; t2=[0,0]
for k in ('foot','road'):
    g=a4.L(f'g_{k}.jsonl'); p=dd(f'p_{k}.jsonl')
    print(k, 'geo scenes', len(g), 'pairs', len(p))
    for c in ['0','small','mid','+s10','+d10','+a10','+s15','+d15','+a15','+s25','+d25','+a25','other']:
        Y=[q['y'] for w in W[k] for q in load(w) if q['cond']==c]
        if c in N: Y+=[q['o'][N[c]][1] for q in g]
        Y+=[x[1] for q in p if c in q['o'] for x in q['o'][c]]
        A=[y for y in Y if y is not None]; s=sum(all(y) for y in A); print(' ', c, f'{s} of {len(A)}  not askable {len(Y)-len(A)}')
        if '25' in c: tot[0]+=s; tot[1]+=len(A)
        if c=='other': t2[0]+=s; t2[1]+=len(A)
print('25 cm', tot, 'other', t2, 'both', tot[0]+t2[0], tot[1]+t2[1])
