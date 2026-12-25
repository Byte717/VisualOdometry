import json, sys
path = sys.argv[1]; mode = sys.argv[2] if len(sys.argv)>2 else 'all'; maxc=int(sys.argv[3]) if len(sys.argv)>3 else 1500
out=[]
for line in open(path, errors='replace'):
    try: d=json.loads(line)
    except: continue
    t=d.get('type'); ts=d.get('timestamp','')[:16]
    if d.get('isSidechain'): continue
    m=d.get('message') or {}
    c=m.get('content')
    if t=='user':
        if isinstance(c,str): txt=c
        elif isinstance(c,list): txt='\n'.join(x.get('text','') for x in c if isinstance(x,dict) and x.get('type')=='text')
        else: txt=''
        if txt.strip() and not txt.lstrip().startswith('<system-reminder>') and 'tool_result' not in str(c)[:50]:
            out.append(('U',ts,txt))
    elif t=='assistant' and isinstance(c,list):
        txt='\n'.join(x.get('text','') for x in c if x.get('type')=='text')
        if txt.strip(): out.append(('A',ts,txt))
if mode=='users': out=[o for o in out if o[0]=='U']
for k,ts,txt in out:
    s=txt if len(txt)<=maxc else txt[:maxc//2]+' [...] '+txt[-maxc//2:]
    print(f'--- {k} {ts}\n{s}')
