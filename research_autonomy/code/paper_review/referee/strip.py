import re,sys,html
t=open(sys.argv[1],errors='ignore').read()
t=re.sub(r'<annotation[^>]*>.*?</annotation>','',t,flags=re.S)
t=re.sub(r'<(script|style)[^>]*>.*?</\1>','',t,flags=re.S)
t=html.unescape(re.sub(r'<[^>]+>',' ',t)); t=re.sub(r'\s+',' ',t)
open(sys.argv[1]+'.txt','w').write(t); print(len(t))
