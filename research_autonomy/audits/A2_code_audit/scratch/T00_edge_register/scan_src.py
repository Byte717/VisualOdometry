import re,glob,sys
files=['code/paper_numbers.out.txt','code/paper_numbers_2.out.txt','code/paper_numbers_3.out.txt']+sorted(glob.glob('code/x12/*.out.txt'))+sorted(glob.glob('experiments/X22_table5_uncut/*.out.txt'))+sorted(glob.glob('experiments/X17_feeding_steps/*.out.txt'))+sorted(glob.glob('experiments/X16_benchmark_cutouts/*.out.txt'))+['audits/A2_code_audit/preserved/recount_x7/out0.txt']
num=r'[−\-+]?\d*\.?\d+'
pat=re.compile(r'\[\s*('+num+r'),\s*('+num+r')\s*\]')
f=lambda s: float(s.replace('−','-'))
for fn in files:
    for i,l in enumerate(open(fn,errors='replace'),1):
        for m in pat.finditer(l):
            try: a,b=f(m.group(1)),f(m.group(2))
            except: continue
            corr = max(abs(a),abs(b))<1.5 and len(m.group(1).split('.')[-1])>=2
            tol=.03 if corr else .6
            if min(abs(a),abs(b))<=tol:
                s=l.strip()
                st=max(0,m.start()-60)
                print(f'{fn.split("/")[-1]}:{i}: {l[st:m.end()+10].strip()}')
