import sys
sys.path.insert(0,'/private/tmp/claude-501/s/183973490038/scratchpad/recount')
from flips import *
out=[]
for p in PROGS:
    b=load('baseline',p)
    for run in RUNS:
        r=load(run,p); m=align(b,r)
        for i,line in enumerate(b):
            j,al=m.get(i,(None,False))
            if not al and line.strip():
                out.append((p,i+1,run,'' if j is None else 'paired', line[:150]))
        # also inserted lines in run
        mb=[mask(x) for x in b]; mr=[mask(x) for x in r]
        sm=difflib.SequenceMatcher(None,mb,mr,autojunk=False)
        for tag,i1,i2,j1,j2 in sm.get_opcodes():
            if tag=='insert': out.append((p,i1,run,'INSERT',' / '.join(r[j1:j2])[:150]))
from collections import defaultdict
g=defaultdict(list)
for p,l,run,k,t in out: g[(p,l,t)].append(run+('*' if k=='paired' else ('+' if k=='INSERT' else '')))
for (p,l,t),v in sorted(g.items()): print(f'{p}:{l} [{",".join(v)}] {t}')
