import json, sys
L=json.load(open(sys.argv[1]))['HAMMER']; M={json.loads(l)['name'] for l in open(sys.argv[2])}; out=[]
recs=sorted({i.split('/')[0] for i,_ in L})
for r in recs:
    for x in ('polarization/intrinsics.txt','extrinsics/tof_to_pol.txt','extrinsics/l515_depth_to_rgb.txt','tof/intrinsics.txt','l515_depth/intrinsics.txt','d435/intrinsics.txt'): out.append(f'{r}/{x}')
for i,p in L:
    r,f=i.split('/'); out.append(f'{r}/polarization/_pose/{f}.txt'); out.append(f'{r}/polarization/_gt/{f}.png')
    if p in ('scene5','scene10','scene2'):
        for k in ('depth_tof','depth_l515','depth_d435','_instance'): out.append(f'{r}/polarization/{k}/{f}.png')
miss=[n for n in out if n not in M]; assert not miss, miss[:5]
open(sys.argv[3],'w').write('\n'.join(out)+'\n'); print(len(out), 'members listed')
