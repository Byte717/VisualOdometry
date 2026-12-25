import json,re,sys
sys.path.insert(0,'/private/tmp/claude-501/s/183973490038/scratchpad/recount')
from flips import PROGS, load, ivs, IV, f
exec(open('cmap.py').read().split("B={p:")[0].split("from flips import")[1].split("\n",1)[1])  # progmap,d
B={p:load('baseline',p) for p in PROGS}
excluded_lines={('last_checks_B',l) for l in (2,3,4,5)}|{('e28_without_diode',l) for l in range(15,24)}|{('e28_without_diode',l) for l in range(40,54)}
pos=set(); per={}
for ci,c in enumerate(d['claims']):
    s=c['script']; progs=set()
    for k,v in progmap.items():
        if k in s: progs.update(v)
    if 'last_checks' in s: progs.update(['last_checks_A','last_checks_B','last_checks_C'])
    if not progs: continue
    got=[]
    for m in IV.finditer(c['value_and_interval']):
        a,b=f(m.group(1)),f(m.group(2)); best=None
        for sgn in (1,-1):
            A,Bv=(a,b) if sgn==1 else (-b,-a)
            for p in progs:
                for i,line in enumerate(B[p]):
                    for k,(l2,h2,cl) in enumerate(ivs(line)):
                        dd=abs(f(l2)-A)+abs(f(h2)-Bv)
                        if dd<=0.31 and (best is None or dd<best[0]): best=(dd,p,i+1,k)
        if best: got.append(best[1:])
    per[ci]=got; pos.update(got)
n=len(pos)
print('claims with located intervals',sum(1 for v in per.values() if v),'unique positions',n,'cells (x9 runs)',n*9)
print('unlocated claims',[ci for ci,v in per.items() if not v])
