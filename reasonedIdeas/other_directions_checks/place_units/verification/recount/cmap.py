import json,re,sys
sys.path.insert(0,'/private/tmp/claude-501/s/183973490038/scratchpad/recount')
from flips import PROGS, load, ivs, IV, f
d=json.load(open('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/place_units/claims_map.json'))
progmap={'paper_numbers.py':['paper_numbers'],'paper_numbers_2':['paper_numbers_2'],'paper_numbers_3':['paper_numbers_3'],'c1_score':['c1_score'],
'e28_without_diode.py':['e28_without_diode'],'e28_without_diode_2':['e28_without_diode_2'],'last_checks':['last_checks_A','last_checks_B','last_checks_C'],
'diode_width':['diode_width'],'x22/judge':['x22_judge'],'x22/after':['x22_after'],'x22/shared.py':['x22_shared'],'x22/shared_after':['x22_shared_after'],'x8_recount':['x8_recount'],
'CLAIM2_RULING':['e28_without_diode','x22_judge']}
B={p:load('baseline',p) for p in PROGS}
fl=json.load(open('flips.json'))['flips']
flipset={}
for x in fl: flipset.setdefault((x['prog'],x['line'],x['k']),[]).append(f"{x['run']}{x['rv']}{x['rc']}")
res={}
for ci,c in enumerate(d['claims']):
    s=c['script']; progs=set()
    for k,v in progmap.items():
        if k in s: progs.update(v)
    if 'last_checks.py' in s or 'last_checks' in s: progs.update(['last_checks_A','last_checks_B','last_checks_C'])
    if not progs: continue
    want=[(m.group(1),m.group(2)) for m in IV.finditer(c['value_and_interval'])]
    hits=[]
    for (lo,hi) in want:
        a,b=f(lo),f(hi)
        found=[]
        for p in sorted(progs):
            for i,line in enumerate(B[p]):
                for k,(l2,h2,cl) in enumerate(ivs(line)):
                    if abs(f(l2)-a)<=0.25 and abs(f(h2)-b)<=0.25: found.append((p,i+1,k,cl))
        hits.append(((lo,hi),found))
    res[ci]=hits
    print(f'## claim {ci} progs={sorted(progs)}')
    for (lo,hi),found in hits:
        fs=[f'{p}:{l}#{k}{cl}'+('!'+';'.join(flipset[(p,l,k)]) if (p,l,k) in flipset else '') for p,l,k,cl in found]
        print(f'   [{lo}, {hi}] -> {len(found)}: '+' | '.join(fs[:6]))
