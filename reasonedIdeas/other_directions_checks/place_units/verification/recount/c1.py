import re
OUT='/private/tmp/claude-501/s/183973490038/scratchpad/pu_mirror/out'
RUNS=['seed','real','real_seed','x2','x4','bstar','ibims2','ibims4','drive']
N=r'-?\d+\.?\d*(?:e-?\d+)?'
T=re.compile(r'\[('+N+r'), ('+N+r'), ('+N+r')\]')
def c(lo,hi): lo,hi=float(lo),float(hi); return 'A' if lo>0 else ('B' if hi<0 else 'I')
def get(run):
    L=open(f'{OUT}/{run}/c1_score.out.txt').read().split('\n')
    return [[(m.group(2),m.group(3),c(m.group(2),m.group(3))) for m in T.finditer(l)] for l in L]
b=get('baseline'); n=0
R={r:get(r) for r in RUNS}
for i,row in enumerate(b):
    for k,(lo,hi,cl) in enumerate(row):
        n+=1
        ch=[f'{r}[{R[r][i][k][0]}, {R[r][i][k][1]}]{R[r][i][k][2]}' for r in RUNS if len(R[r][i])==len(row) and R[r][i][k][2]!=cl]
        bad=[r for r in RUNS if len(R[r][i])!=len(row)]
        if ch or bad: print(f'c1_score:{i+1}#{k} [{lo}, {hi}]{cl} :: {"; ".join(ch)} {"MISALIGNED "+str(bad) if bad else ""}')
print('c1 intervals',n)
