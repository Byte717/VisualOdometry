"""read an arXiv HTML page from stdin, print plain text; optional: from marker, to marker, max chars"""
import re, sys, html
def main(argc,*argv):
    s=sys.stdin.read(); s=re.sub(r'(?s)<(script|style|head|nav)[^>]*>.*?</\1>',' ',s); s=re.sub(r'(?s)<annotation[^>]*>.*?</annotation>','',s); s=re.sub(r'(?s)<svg.*?</svg>','',s)
    s=re.sub(r'(?i)<(h[1-6])[^>]*>',r'\n\n### ',s); s=re.sub(r'(?i)</(p|div|tr|h[1-6]|li|figcaption|section)>','\n',s); s=re.sub(r'(?i)</t[dh]>',' | ',s); s=re.sub(r'<[^>]+>','',s); s=html.unescape(s); s=re.sub(r'[ \t\xa0]+',' ',s); s=re.sub(r'\n\s*\n+','\n',s)
    if argc<2: print(len(s)); print('\n'.join('%7d %s'%(m.start(),m.group(0)[:110].strip()) for m in re.finditer(r'### *[^\n]*\n?[^\n]*',s))); return 0
    a,b=int(argv[1]),int(argv[2]); print(s[a:b]); return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
