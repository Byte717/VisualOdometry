import json, sys, types, numpy as np
X='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X14_old_truth/'
sys.path.insert(0, X)
import size
U={u['set']:u for u in json.load(open(X+'units.json'))}
# fake sample.left_out and np.load to supply stored widths
class Z(dict): pass
size.sample.left_out=lambda data,s,*a: [dict(npz=s)]
real_load=np.load
size.np.load=lambda p: {'depth': np.zeros((2, U[p.split('/')[-1]]['width']))}
size.sample.DIRS={s:'x' for s in U}
import io, contextlib
out='/private/tmp/claude-501/s/696709316433/scratchpad/units_redo.json'
with contextlib.redirect_stdout(io.StringIO()):
    size.units(X+'size.json', X+'along.json', out, 'd')
A=json.load(open(out)); B=json.load(open(X+'units.json'))
print('identical' if A==B else 'DIFF'); 
for a,b in zip(A,B):
    if a!=b: print(a['set'], {k:(a[k],b[k]) for k in a if a[k]!=b.get(k)})
