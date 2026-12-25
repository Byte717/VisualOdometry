import json, sys
L=json.load(open(sys.argv[1]))['HAMMER']; M={json.loads(l)['name'] for l in open(sys.argv[2])}; out=[]
for i,p in L:
    r,f=i.split('/'); out += [f'{r}/l515_rgb/_pose/{f}.txt', f'{r}/l515_rgb/_gt/{f}.png']
    if p in ('scene5','scene10','scene2'): out += [f'{r}/l515_depth/depth/{f}.png', f'{r}/l515_depth/_gt/{f}.png', f'{r}/l515_depth/_pose/{f}.txt', f'{r}/l515_rgb/_instance/{f}.png']
miss=[n for n in out if n not in M]; assert not miss, miss[:5]; open(sys.argv[3],'w').write('\n'.join(out)+'\n'); print(len(out), 'members listed')
