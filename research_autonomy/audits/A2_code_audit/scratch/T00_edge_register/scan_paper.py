import re,sys
L=open('reports/PAPER_DRAFT.md').read().split('\n')
num=r'[−\-+]?\d*\.?\d+'
pat=re.compile(r'('+num+r')\s*%?\s*\[('+num+r'),\s*('+num+r')\]')
def f(s): return float(s.replace('−','-'))
for i,l in enumerate(L,1):
    for m in pat.finditer(l):
        p,a,b=m.group(1),m.group(2),m.group(3)
        try: pv,av,bv=f(p),f(a),f(b)
        except: continue
        corr = ('.' in a and not re.search(r'\d\.',a)) or abs(bv)<1.01 and abs(av)<1.01 and ('.' in b and b.lstrip('−-+').startswith('.'))
        tol=.03 if corr else .6
        near0 = min(abs(av),abs(bv))<=tol or (av<0<bv and min(abs(av),abs(bv))<=tol)
        if near0:
            ctx=l[max(0,m.start()-90):m.end()+60].replace('\n',' ')
            print(f'{i}: {m.group(0)} | {"corr" if corr else "pct"} | ...{ctx}...')
