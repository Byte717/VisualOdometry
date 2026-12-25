import re, sys, difflib, json, os
OUT='/private/tmp/claude-501/s/183973490038/scratchpad/pu_mirror/out'
RUNS=['seed','real','real_seed','x2','x4','bstar','ibims2','ibims4','drive']
PROGS=['paper_numbers','paper_numbers_2','paper_numbers_3','c1_score','e28_without_diode','e28_without_diode_2','last_checks_A','last_checks_B','last_checks_C','diode_width','x22_judge','x22_after','x22_shared','x22_shared_after','x8_recount']
NUM=r'[-−+]?(?:\d+\.?\d*|\.\d+)'
IV=re.compile(r'\[\s*('+NUM+r')\s*,\s*('+NUM+r')\s*\]')
def f(s): return float(s.replace('−','-'))
def neg(s): return s.strip().startswith(('-','−'))
def cls(lo,hi):
    a,b=f(lo),f(hi)
    if a>0 or (a==0 and not neg(lo)): return 'A'
    if b<0 or (b==0 and neg(hi)): return 'B'
    return 'I'
def ivs(line): return [(m.group(1),m.group(2),cls(m.group(1),m.group(2))) for m in IV.finditer(line)]
def mask(line): return re.sub(NUM,'#',line)
def load(run,p):
    return open(f'{OUT}/{run}/{p}.out.txt').read().split('\n')
def align(b,r):
    """return dict baseline_idx -> (run_idx, aligned_flag)"""
    mb=[mask(x) for x in b]; mr=[mask(x) for x in r]
    sm=difflib.SequenceMatcher(None,mb,mr,autojunk=False)
    m={}
    for tag,i1,i2,j1,j2 in sm.get_opcodes():
        if tag=='equal':
            for k in range(i2-i1): m[i1+k]=(j1+k,True)
        elif tag=='replace':
            # pair in order when counts match
            if i2-i1==j2-j1:
                for k in range(i2-i1): m[i1+k]=(j1+k,False)
            else:
                for k in range(i2-i1): m[i1+k]=(None,False)
        elif tag=='delete':
            for k in range(i2-i1): m[i1+k]=(None,False)
    return m
res=[]; notal=[]; ncells=0
for p in PROGS:
    b=load('baseline',p)
    maps={run:(load(run,p),align(b,load(run,p))) for run in RUNS}
    for i,line in enumerate(b):
        bi=ivs(line)
        if not bi: continue
        row={}
        for run in RUNS:
            r,m=maps[run]
            j,al=m.get(i,(None,False))
            if j is None:
                notal.append((p,i+1,run,'no partner')); row[run]=None; continue
            ri=ivs(r[j])
            if len(ri)!=len(bi):
                notal.append((p,i+1,run,'count differs')); row[run]=None; continue
            if not al: notal.append((p,i+1,run,'line not aligned (classified)'))
            row[run]=ri
        for k,(lo,hi,c) in enumerate(bi):
            ncells+=1
            for run in RUNS:
                if row[run] is None: continue
                if row[run][k][2]!=c:
                    res.append(dict(prog=p,line=i+1,k=k,base=f'[{lo}, {hi}]',bc=c,run=run,rv=f'[{row[run][k][0]}, {row[run][k][1]}]',rc=row[run][k][2],
                        seed=(f'[{row["seed"][k][0]}, {row["seed"][k][1]}]'+row['seed'][k][2]) if row['seed'] else None,
                        real_seed=(f'[{row["real_seed"][k][0]}, {row["real_seed"][k][1]}]'+row['real_seed'][k][2]) if row['real_seed'] else None,
                        text=line[:200]))
json.dump(dict(flips=res,notal=notal,ncells=ncells),open('/private/tmp/claude-501/s/183973490038/scratchpad/recount/flips_sign.json','w'),indent=1)
print('baseline intervals',ncells,'flip cells',len(res),'notaligned',len(notal))
from collections import Counter
print(Counter((x[0],x[2],x[3]) for x in notal))
