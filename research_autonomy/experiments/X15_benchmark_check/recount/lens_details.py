import json,sys,statistics as st
d=json.load(open(sys.argv[1]));V=d['V']
print(V['pairs'],V['dropped']);print(V['usable_by_scene_kind'])
print('ranges',json.dumps(V['ranges']))
for t in ('by_kind','by_scene','by_scene_all','by_code'):
    print(t)
    for k,v in V[t].items(): print('  ',k,v['n'],'f %.2f turn %.3f'%(v['f'],v['turn']),'L887',v['L887'],'L1321',v['L1321'],'EVEN',v['EVEN'])
print(V['h_miss'])
D=[r for r in d['rows'] if r['kind'] in('side','tilt')]
for k in('side','tilt'):
    s=sorted(r['L1321']['s'] for r in D if r['kind']==k);f=sorted(r['f'] for r in D if r['kind']==k);t=sorted(r['turn'] for r in D if r['kind']==k);n=len(s)
    q=lambda x:[round(x[int(p*(n-1))],4) for p in(0,.05,.25,.5,.75,.95,1)]
    print(k,'s',q(s),'f',q(f),'turn',q(t),'n_in med',st.median(r['n_in'] for r in D if r['kind']==k))
    print('  L1321 stated miss q',q(sorted(r['L1321']['stated'] for r in D if r['kind']==k)))
