import re, hashlib, collections
P='/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main/moge2/ETH3D.jsonl'
c=collections.Counter(); fr=collections.defaultdict(list)
for l in open(P):
    f=re.search(r'"filename": ?"([^"]+)"', l[:400])[1]; s=f.split('/')[0]
    if int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(),16)%100>=80: c['LOCKED']+=1; continue
    c[s]+=1; fr[s].append(f)
print(c)
for s in ('relief','relief_2'): print(s, sorted(fr[s])[:2], sorted(fr[s])[-2:])
