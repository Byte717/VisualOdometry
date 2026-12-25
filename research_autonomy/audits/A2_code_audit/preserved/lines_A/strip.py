import re,sys,html
t=open(sys.argv[1],errors='ignore').read()
t=re.sub(r'<(script|style|annotation)[^>]*>.*?</\1>','',t,flags=re.S)
t=re.sub(r'</(p|tr|h\d|li|div)>','\n',t); t=re.sub(r'<[^>]+>',' ',t); t=html.unescape(t)
t=re.sub(r'[ \t]+',' ',t); t=re.sub(r'\n\s*\n+','\n',t); open(sys.argv[2],'w').write(t)
