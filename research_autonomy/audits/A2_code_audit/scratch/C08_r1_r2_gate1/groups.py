import sys, json, collections, re, hashlib
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R1')
import r10_dimed as d
pub = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main'
c = collections.Counter(); n = collections.Counter()
for ds in d.SETS:
    for l in open(f'{pub}/moge2/{ds}.jsonl'):
        f = json.loads(l)['filename']
        if ds == 'ETH3D' and d.locked(f.split('/')[0]): continue
        c[ds, d.group(ds, f)] += 1; n[ds] += 1
print({s: (n[s], sum(1 for k in c if k[0] == s)) for s in d.SETS})
