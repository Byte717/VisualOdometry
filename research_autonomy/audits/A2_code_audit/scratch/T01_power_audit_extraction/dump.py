import json, sys
P='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/power_audit/'
ext={u['id']:u for b in json.load(open(P+'extraction.json')) for u in b['units']}
ids=sys.argv[1:] or list(ext)
for i in ids:
    u=ext[i]
    print('##',i,'|',u.get('verdict','')[:150])
    for c in u.get('conditions',[]):
        print('  C:',c.get('name','')[:120])
        print('    bar',c.get('bar'),'side',c.get('failing_side'),'est',c.get('estimate'),'ci',c.get('ci_low'),c.get('ci_high'),'units',c.get('bar_units',''))
        print('    bar_src',str(c.get('bar_source',''))[:200])
        print('    int_src',str(c.get('interval_source',''))[:200])
    for f in u.get('proxy_flags',[]):
        print('  F:',f['flag'][:80],'|',f['quote'][:120],'|',f['source'])
    if u.get('problems'): print('  P:',str(u['problems'])[:300])
