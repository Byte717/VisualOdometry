import json, sys, glob, warnings, numpy as np
from scipy.stats import beta
warnings.simplefilter('ignore')
def cp(k, n): return (0 if k == 0 else beta.ppf(.025, k, n-k+1)), (1 if k == n else beta.ppf(.975, k+1, n-k))
def load(w, lo=2000): return [q for q in map(json.loads, open(f'x_{w}.jsonl')) if q['seed'] >= lo] if glob.glob(f'x_{w}.jsonl') else []
C = ['0', 'small', 'mid', '+s10', '+d10', '+a10', '+s15', '+d15', '+a15', '+s25', '+d25', '+a25', 'other']
if __name__ == '__main__':
    print(f"{'':30s}", *[f'{c:>10}' for c in C])
    for g, W in {'busy': ('busy',), 'poor': ('poor',), 'crowd (own)': ('crowd',), 'FOOT': ('busy', 'poor', 'crowd'), 'truck': ('truck',), 'jam (own)': ('jam',), 'TRUCKS': ('truck', 'jam')}.items():
        R = [q for w in W for q in load(w)]
        if not R: continue
        for k in ('y', 'y_old'):
            o = []
            for c in C:
                A = [q for q in R if q['cond'] == c]; y = sum(q[k] is not None and all(q[k]) for q in A); o.append(f"{y:3d}/{len(A):2d} {y/max(len(A),1):.2f}")
            print(f"{g:13s} {k:6s} n {len({(q['world'], q['seed']) for q in R}):3d}   ", *[f'{x:>10}' for x in o])
        print(f"{'':13s} cannot be asked {sum(q['y'] is None for q in R)}, outlines middle {np.median([q['n'] for q in R]):.0f}, 5% {np.quantile([q['n'] for q in R], .05):.0f}, cpu {np.median([q['cpu'] for q in R])}, q2 no at right/small {sum(q['y'] is not None and not q['y'][1] for q in R if q['cond'] in ('0','small'))}, at other yes to q2 {np.mean([q['y'][1] for q in R if q['cond']=='other' and q['y'] is not None]):.2f}")
