import json,sys
sys.path.insert(0,'/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/power_audit')
from classify import cond_class, unit_class
P='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/power_audit/'
ext={u['id']:u for b in json.load(open(P+'extraction.json')) for u in b['units']}
ids=[u['id'] for u in json.load(open(P+'units.json'))['kill_units']]
for i in ids:
    for c in ext[i]['conditions']:
        cc=cond_class(c)
        if cc=='inconsistent' or (c.get('ci_level') not in (95,None)) or c.get('bar_fixed_before_result') not in ('yes',):
            print(i,'|',c['name'][:50],'|',cc,'| lvl',c.get('ci_level'),'| fixed',str(c.get('bar_fixed_before_result'))[:80])
# informative units resting on a single informative condition
for i in ids:
    cl=[cond_class(c) for c in ext[i]['conditions']]
    if unit_class(ext[i])=='informative' and cl.count('informative')==1:
        c=[c for c in ext[i]['conditions'] if cond_class(c)=='informative'][0]
        print('SINGLE',i,'|',c['name'][:60],'| bar',c['bar'],'ci',c['ci_low'],c['ci_high'])
