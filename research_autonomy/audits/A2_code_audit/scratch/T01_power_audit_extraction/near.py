import json,sys
sys.path.insert(0,'/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/power_audit')
from classify import cond_class, unit_class
P='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/power_audit/'
ext={u['id']:u for b in json.load(open(P+'extraction.json')) for u in b['units']}
rec={u['id']:u for u in json.load(open(P+'recount.json'))['units']}
ids=[u['id'] for u in json.load(open(P+'units.json'))['kill_units']]
for i in ids:
    for c in ext[i]['conditions']:
        lo,hi,bar=c.get('ci_low'),c.get('ci_high'),c.get('bar')
        if None in (lo,hi,bar): continue
        scale=max(abs(lo),abs(hi),abs(bar),1e-9)
        d=min(abs(lo-bar),abs(hi-bar))
        if d<=0.03*scale+1e-12: print(i,'|',c['name'][:60],'| bar',bar,'ci',lo,hi,'|',cond_class(c), '| unit',unit_class(ext[i]))
