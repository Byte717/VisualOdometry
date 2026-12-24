import sys,re,html
t=open(sys.argv[1],errors='ignore').read(); t=re.sub(r'(?s)<(script|style).*?</\1>','',t); t=html.unescape(re.sub(r'<[^>]+>',' ',t)); t=re.sub(r'\s+',' ',t)
for k in sys.argv[2:]:
    for m in list(re.finditer(k,t))[:4]: print('['+k+']',t[max(0,m.start()-130):m.end()+130]); 
