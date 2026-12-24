import re,hashlib,json,os,pickle,math
D='/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'
S=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
lk=lambda s:int(hashlib.sha256(('v6split1:eth3d:'+s).encode()).hexdigest(),16)%100>=80
rx=re.compile(r'"filename": ?"([^"]+)","metric_scale": ?([^,}]+)')
fn=re.compile(r'"filename": ?"([^"]+)"')
o={}
for m in sorted(os.listdir(D)):
    if not os.path.isdir(D+m): continue
    o[m]={}
    for s in S:
        d={};bad=0
        p=D+m+'/'+s+'.jsonl'
        if not os.path.exists(p): print('no',m,s); continue
        for l in open(p):
            h=l[:400]
            n=fn.search(h).group(1)
            if s=='ETH3D' and lk(n.split('/')[0]): continue
            q=rx.search(h); v=q.group(2) if q else json.loads(l)['metric_scale']
            try: v=float(v)
            except Exception: v=float('nan')
            if not (v>0 and math.isfinite(v)): bad+=1; continue
            assert n not in d
            d[n]=-math.log(v)
        o[m][s]=d
        if bad: print('bad',m,s,bad)
    
pickle.dump(o,open('dimed.pkl','wb'))
print(len(o),{s:len(o['moge2'][s]) for s in S})
