"""Puts the repaired DIODE rows of UniDepthV2 into a copy of the stored rows; checks everything that must not change. usage: lens_merge.py <old jsonl> <repair jsonl> <out dir>"""
import json, sys, os, shutil
old, new, out = sys.argv[1:4]; O = [json.loads(l) for l in open(old)]; N = {(r['id'], r['var'], r['reg']): r for r in map(json.loads, open(new))}
D = [r for r in O if r['set'] == 'DIODE' and r['var'] in ('full', 'crop')]; print('rows', len(O), 'DIODE full+crop', len(D), 'repair rows', len(N)); assert len(D) == len(N) == 432 and all((r['id'], r['var'], r['reg']) in N for r in D)
g = lambda v: max(abs(r['e']-N[r['id'], r['var'], r['reg']][v]) for r in D if r['var'] == 'full'); h = [abs(r['e']-N[r['id'], 'crop', r['reg']]['e_old']) for r in D if r['var'] == 'crop']; print('full photos: stored against new run %.5f (repair) %.5f (old way); crops, old way against stored: %.5f' % (g('e'), g('e_old'), max(h)))
C = [N[r['id'], 'crop', r['reg']] for r in D if r['var'] == 'crop']; print('crop map shapes, old way', {tuple(c['shape_old']) for c in C}, 'repaired', {tuple(c['shape_new']) for c in C}); m = lambda reg, k: sum(c[k] for c in C if c['reg'] == reg)/108; print('mean crop error, camera given: old %.3f repaired %.3f; not given: old %.3f repaired %.3f' % (m('K', 'e_old'), m('K', 'e'), m('U', 'e_old'), m('U', 'e')))
for r in O:
    if r['set'] == 'DIODE' and r['var'] == 'crop':
        q = N[r['id'], 'crop', r['reg']]; r['e'], r['n'], r['fov'] = q['e'], q['n'], q['fov']
os.makedirs(out, exist_ok=True); open(f'{out}/unidepth_v2.jsonl', 'w').writelines(json.dumps(r)+'\n' for r in O); [shutil.copy(f'{os.path.dirname(old)}/{m}.jsonl', out) for m in ('moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d')]; print('DONE')
