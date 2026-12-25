import re,glob,subprocess
P=open('reports/PAPER_DRAFT.md').read().replace('−','-')
def norm(s):
    s=s.replace('−','-'); neg=s.startswith('-'); s=s.lstrip('+-')
    if s.startswith('0.'): s=s[1:]
    return ('-' if neg else '')+s
pint=set(re.findall(r'\[\s*([-+]?\d*\.?\d+),\s*([-+]?\d*\.?\d+)\s*\]',P))
pn=set((norm(a),norm(b)) for a,b in pint)
out=subprocess.run(['python3','audits/A2_code_audit/scratch/T00_edge_register/scan_src.py'],capture_output=True,text=True).stdout
for l in out.splitlines():
    hits=[]
    for a,b in re.findall(r'\[\s*([−\-+]?\d*\.?\d+),\s*([−\-+]?\d*\.?\d+)\s*\]',l):
        k=(norm(a),norm(b))
        if k in pn: hits.append(k)
    if hits: print('PRINTED',hits,'|',l[:170])
